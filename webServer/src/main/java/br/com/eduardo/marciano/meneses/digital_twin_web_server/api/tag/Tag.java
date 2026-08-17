package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.persistence.identifier.AssignedOrGeneratedIdentifier;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.ManyToMany;
import jakarta.persistence.Table;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

import java.util.HashSet;
import java.util.Set;

@Entity
@Table(name = "tags")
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

	@Column(nullable = false, unique = true)
	private String name;

	@ManyToMany(mappedBy = "tags")
	private Set<Article> articles = new HashSet<>();
}
