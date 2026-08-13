package br.com.eduardo.marciano.meneses.digital_twin_web_server.configuration;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationProperties;
import org.springframework.boot.hibernate.autoconfigure.HibernatePropertiesCustomizer;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration(proxyBeanMethods = false)
public class HibernateSecondLevelCacheConfiguration {

	private static final String USE_SECOND_LEVEL_CACHE = "hibernate.cache.use_second_level_cache";
	private static final String USE_QUERY_CACHE = "hibernate.cache.use_query_cache";
	private static final String CACHE_REGION_FACTORY = "hibernate.cache.region.factory_class";
	private static final String JCACHE_PROVIDER = "hibernate.javax.cache.provider";
	private static final String JCACHE_URI = "hibernate.javax.cache.uri";
	private static final String MISSING_CACHE_STRATEGY = "hibernate.javax.cache.missing_cache_strategy";

	@Bean
	public HibernatePropertiesCustomizer hibernateSecondLevelCacheCustomizer(ApplicationProperties applicationProperties) {
		return hibernateProperties -> {
			boolean enabled = applicationProperties.application().cache().enabled();
			hibernateProperties.put(USE_SECOND_LEVEL_CACHE, enabled);
			hibernateProperties.put(USE_QUERY_CACHE, enabled);
			if (enabled) {
				hibernateProperties.put(CACHE_REGION_FACTORY, "jcache");
				hibernateProperties.put(JCACHE_PROVIDER, "org.ehcache.jsr107.EhcacheCachingProvider");
				hibernateProperties.put(JCACHE_URI, "ehcache.xml");
				hibernateProperties.put(MISSING_CACHE_STRATEGY, "fail");
			}
		};
	}
}
