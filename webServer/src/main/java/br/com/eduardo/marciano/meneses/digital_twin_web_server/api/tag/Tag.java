package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.persistence.identifier.AssignedOrGeneratedIdentifier;
import jakarta.persistence.Cacheable;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.ManyToMany;
import jakarta.persistence.Table;
import jakarta.persistence.Version;
import lombok.Getter;

import lombok.NoArgsConstructor;
import lombok.Setter;
import org.hibernate.annotations.Cache;
import org.hibernate.annotations.BatchSize;
import org.hibernate.annotations.CacheConcurrencyStrategy;

import java.util.HashSet;
import java.util.Set;

@Entity
@Table(name = "tags")
@Cacheable
@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "tag")
@Getter @Setter
@NoArgsConstructor
public class Tag {

	public Tag(Long id) {
		this.id = id;
	}

	public Tag(Long id, String name) {
        this(id);
		this.name = name;
	}

	@Id
	@AssignedOrGeneratedIdentifier
	private Long id;

	@Version
	@Column(nullable = false)
	private Long version;

	@Column(nullable = false, unique = true)
	private String name;

    @BatchSize(size = 100)
	@ManyToMany(mappedBy = "tags")
	@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "tag-articles")
	private Set<Article> articles = new HashSet<>();
}
