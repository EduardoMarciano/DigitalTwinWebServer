package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata;

import jakarta.persistence.QueryHint;
import org.hibernate.jpa.HibernateHints;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.QueryHints;

import java.util.Optional;

public interface ApplicationInformationRepository extends JpaRepository<ApplicationInformation, Long> {

	@QueryHints(@QueryHint(name = HibernateHints.HINT_CACHEABLE, value = "true"))
	Optional<ApplicationInformation> findByApplicationName(String applicationName);
}
